"""
Write the evaluation report as eval/results/report.pdf and REPORT.md.

    uv run python eval/make_report.py
"""

import csv
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape, unescape

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
sys.path.insert(0, str(EVAL_DIR.parent))

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from eval.compare import percent, rows

RUN_NAMES = ["Before", "Reranker", "Reranker + filter"]

STYLES = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=STYLES["BodyText"], fontSize=10, leading=14, spaceAfter=6)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
HEAD = ParagraphStyle("Head", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)


def reviewed_faithful(run: str, summary: dict, review: list[dict]) -> str:
    """Faithful answers left after the ones a manual read found unsupported."""
    faithful = summary["answers"]["faithful"]
    rejected = sum(1 for row in review if row["run"] == run)
    return percent(faithful["count"] - rejected, faithful["total"])


def correct_answers(repeats: list[dict], setting: str, question_id: str) -> str:
    answers = [r for r in repeats if r["setting"] == setting and r["id"] == question_id]
    return f"{sum(r['correct'] == 'yes' for r in answers)} of {len(answers)}"


# The report is a list of blocks, so the PDF and markdown always match:
# ("title" | "heading" | "text", content), ("table", header, body, widths in mm)
# or ("page break",). Text may use <b>.


def pdf_table(header: list[str], body: list[list[str]], widths: list[float]) -> Table:
    data = [[Paragraph(escape(cell), HEAD) for cell in header]]
    data += [[Paragraph(escape(str(cell)), CELL) for cell in row] for row in body]
    result = Table(data, colWidths=[width * mm for width in widths], repeatRows=1)
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5f8")]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d1dc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return result


def metric_rows(result: dict, run: str, review: list[dict]) -> dict[str, str]:
    metrics = rows(result["summary"])
    metrics["Faithful answers, automatic check"] = metrics.pop("Faithful answers")
    metrics["Faithful answers, after manual review"] = reviewed_faithful(
        run, result["summary"], review
    )
    return metrics


def to_pdf(blocks: list[tuple]) -> list:
    styles = {"title": STYLES["Title"], "heading": STYLES["Heading2"], "text": BODY}
    story = []

    for kind, *content in blocks:
        if kind == "page break":
            story.append(PageBreak())
        elif kind == "table":
            story += [pdf_table(*content), Spacer(1, 8)]
        else:
            story.append(Paragraph(content[0], styles[kind]))

    return story


def to_markdown(blocks: list[tuple]) -> str:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"

    parts = []

    for kind, *content in blocks:
        if kind == "table":
            header, body, _ = content
            parts.append("\n".join([line(header), "|---" * len(header) + "|", *map(line, body)]))
        elif kind != "page break":
            prefix = {"title": "# ", "heading": "## ", "text": ""}[kind]
            text = content[0].replace("<b>", "**").replace("</b>", "**")
            parts.append(prefix + unescape(text))

    return "\n\n".join(parts) + "\n"


def build_report(
    before: dict, after: dict, filtered: dict, review: list[dict], repeats: list[dict]
) -> list[tuple]:
    def heading(content: str) -> tuple:
        return ("heading", content)

    def text(content: str) -> tuple:
        return ("text", content)

    def table(header: list[str], body: list[list[str]], widths: list[float]) -> tuple:
        return ("table", header, body, widths)

    old = metric_rows(before, "baseline", review)
    new = metric_rows(after, "reranked", review)
    best = metric_rows(filtered, "reranked_filtered", review)
    config = before["config"]
    judge = before["summary"]["judge_check"]

    def rank(result: dict) -> str:
        if result["type"] == "not_in_doc":
            return "n/a"
        return str(result["first_hit_rank"] or "not in top 20")

    return [
        ("title", "InsureIntel AI: retrieval evaluation"),
        text(
            "InsureIntel AI answers questions about insurance documents and shows the pages it "
            "used. This report measures how often it finds the right page, and what improved "
            f"it. All three runs were made on {before['run_at'][:10]}."
        ),
        heading("Result"),
        text(
            "The app splits each document into short pieces of text, called chunks, and gives "
            "the best 3 to a language model. Adding a reranker, a second model that re-sorts "
            "the search results, put the right page in the top 3 chunks for "
            f"{after['summary']['retrieval']['all']['hits_at_3']} of 32 questions, up from "
            f"{before['summary']['retrieval']['all']['hits_at_3']}. The gain in the top 3 "
            "comes from questions whose answer sits in a table."
        ),
        text(
            "Tables were the weak spot before, probably because reading a PDF turns a table into a run "
            "of plain text that the first search matches poorly. The reranker reads the "
            "question and each chunk together, which likely explains the gain."
        ),
        text(
            "The app also gives up less often on questions it could answer: "
            f"{after['summary']['answers']['answerable_refused']['count']} of 96 answers, down "
            f"from {before['summary']['answers']['answerable_refused']['count']}. The "
            "cost is slower retrieval, by about 0.15 seconds a question."
        ),
        text(
            "The last setup also searches only the right insurer's document, which assumes the "
            "user picks the right policy, and labels worked examples for the model. It raised "
            "the top 3 to "
            f"{filtered['summary']['retrieval']['all']['hits_at_3']} of 32. That gain comes "
            "from normal questions. The app also said it didn't know in all "
            f"{filtered['summary']['answers']['unanswerable_handled']['count']} answers to "
            "questions the documents don't answer, up from 9. Some answers are still wrong."
        ),
        text(
            "<b>What this does not show.</b> Whether answers are correct was not scored. "
            "\"Faithful\" below means that an answer is supported by the text the model was "
            "given, which is not the same. The answers came from Llama 3.2 3B on a laptop. "
            "The live demo uses a different model, gpt-oss-120b, and searches one uploaded PDF "
            "at a time, so the answer figures do not describe the demo."
        ),
        heading("How the app works"),
        text(
            "<b>1. Reading.</b> Each PDF is read page by page, and every page keeps its file "
            "name and page number."
        ),
        text(
            "<b>2. Chunking.</b> Each page is cut into pieces of up to 1,000 characters, with "
            "200 characters of overlap. A chunk never crosses a page."
        ),
        text(
            "<b>3. Searching.</b> Chunks are stored in ChromaDB as embeddings, which are "
            "numbers that capture meaning. A question is turned into numbers the same way, "
            "and the 3 closest chunks are used. The search covers every indexed document."
        ),
        text(
            "<b>4. Answering.</b> Llama 3.2 3B gets those 3 chunks. It is told to use only "
            "them, and to say when they don't hold the answer."
        ),
        heading("What was changed"),
        text(
            "<b>An evaluation script</b> runs every question through the app's own code on a "
            "fresh database, so the app's stored documents are never touched."
        ),
        text(
            "<b>A reranker</b> takes the 20 closest chunks, scores each one against the "
            "question and keeps the best 3. It was worth trying because the right page was "
            f"already in the top 20 for {before['summary']['retrieval']['all']['hits_at_20']} "
            "of 32 questions, but often not in the top 3. It is off unless RERANKER_ENABLED "
            "is set to true. With it off, retrieval returned the same chunks as before."
        ),
        text(
            "<b>An insurer filter</b> stores the insurer with each chunk, and can limit the "
            "search to one insurer. The Streamlit app shows it as a policy dropdown and the "
            "API as an optional parameter. It is off unless INSURER_FILTER_ENABLED is true."
        ),
        text(
            "<b>Worked-example labels</b> mark chunks that hold a made-up claim, and tell the "
            "model that examples are not policy terms. They are off unless "
            "EXAMPLE_LABELS_ENABLED is true. Documents indexed before the filter and labels were "
            "added need indexing again."
        ),
        text(
            "<b>Small supporting changes.</b> The storage and search code can now point at "
            "another database, and answering is its own function. The defaults are unchanged."
        ),
        heading("Results"),
        text(
            "Before is the app as it was. The last column has the reranker, the insurer filter "
            "and the worked-example labels all on."
        ),
        table(
            ["Metric", *RUN_NAMES[:2], "Reranker + filter + labels"],
            [[k, old[k], new[k], best[k]] for k in old],
            [64, 34, 34, 38],
        ),
        heading("How it was measured"),
        text(
            "36 questions over three Australian insurance documents (AAMI car, NRMA home, "
            f"Cover-More travel), indexed into a fresh database of {config['chunks_indexed']} "
            "chunks for each run. 32 questions are answerable (13 from tables, 19 normal) and "
            "4 are not answered by the documents."
        ),
        text(
            "A hit means a retrieved chunk is on a labelled answer page of the right document. "
            "MRR is the mean of 1/rank of the first hit in the top 20, counting 0 if there is "
            f"none. Each question was answered {config['answer_runs']} times by "
            f"{config['llm']} from the top {config['answer_k']} chunks."
        ),
        text(
            "The reranked run retrieves 20 chunks, scores them with "
            f"{after['config']['reranker']} and keeps the best 3."
        ),
        text(
            "In the filtered run, each question searches only the document it was written for. "
            "That stands for a user who picks the right policy in the dropdown."
        ),
        heading("Two hard questions, tested again"),
        text(
            "Every question has a short id. Two that the reranker alone got wrong were tried "
            "again: <b>aami-12</b> (\"What is the dollar amount of the standard excess?\", which "
            "the AAMI document doesn't say) and <b>nrma-10</b> (\"What does the Safety net "
            "benefit pay and who gets it?\")."
        ),
        text(
            "Each was answered 10 more times with the filter, the labels, both and neither. "
            "All runs used the reranker. The table counts correct answers."
        ),
        table(
            ["Setting", "aami-12", "nrma-10"],
            [
                [setting, *(correct_answers(repeats, setting, q) for q in ("aami-12", "nrma-10"))]
                for setting in dict.fromkeys(row["setting"] for row in repeats)
            ],
            [70, 50, 50],
        ),
        text(
            "<b>aami-12 is fixed by the filter.</b> It asks for a dollar amount the AAMI "
            "document doesn't give. The app used to take one from another insurer's example. "
            "With only AAMI chunks, it says the amount isn't given."
        ),
        text(
            "<b>nrma-10 is not fixed.</b> The page with the real limit is still not in the top "
            "20, even with the filter. The model gets a worked example instead and gives its "
            "amount as the limit, although the chunk is labelled as an example."
        ),
        text(
            "<b>The example labels did not help on either question.</b> The small model "
            "repeats the label and then uses the amount anyway."
        ),
        heading("Problems met and how they were handled"),
        text(
            "<b>The NRMA PDF could not be opened.</b> It is encrypted, and the PDF reader "
            "needs an extra package, cryptography, for that. Adding it fixed the problem for "
            "the app as well as the evaluation."
        ),
        text(
            "<b>File names did not match.</b> The question file and the PDFs on disk use "
            "different names. The script maps one to the other, and no files were renamed."
        ),
        text(
            "<b>The first faithfulness judge was unreliable.</b> Faithfulness asks whether an "
            "answer is supported by the chunks it was given. The first version, using the "
            "local Llama model, rejected too many answers known to be correct. The "
            "prompt was rewritten, and an exact check was added that every figure in the "
            "answer appears in the source text. On answers with a known verdict, the final "
            f"version accepted {judge['correct_answers_accepted']['count']} of "
            f"{judge['correct_answers_accepted']['total']} correct ones. It rejected "
            f"{judge['changed_figures_rejected']['count']} of "
            f"{judge['changed_figures_rejected']['total']} with changed figures and "
            f"{judge['other_policy_answers_rejected']['count']} of "
            f"{judge['other_policy_answers_rejected']['total']} taken from another policy."
        ),
        text(
            "<b>The judge was still too lenient on real answers.</b> Claude, an AI assistant, read every "
            "answer it passed and rejected the ones listed at the end of this report. That is why "
            "there are two faithfulness figures. Quote the one after manual review."
        ),
        text(
            "<b>One phrase was missed.</b> After the first two runs, the check for \"I don't know\" "
            "answers turned out to miss \"I don't have information\". It was fixed, and both "
            "runs were rescored from their saved answers. Two reranked answers changed and no "
            "baseline answers did."
        ),
        text(
            "<b>There were no automated tests.</b> The older test files are scripts that print "
            "output. They were run before and after adding the reranker and retrieved the same chunks. "
            "Automated tests were added for the new code."
        ),
        heading("What is still wrong"),
        text(
            "<b>Chunks from the wrong insurer, unless a policy is picked.</b> The filter fixes "
            "this only when it is switched on and the user picks a policy. With All, similar "
            "wording in another policy can still win."
        ),
        text(
            "<b>Worked examples read as policy terms.</b> In the filtered run this still "
            "happened in all 3 answers to nrma-08 and to nrma-10. Leaving example chunks out of "
            "the search is the suggested next step."
        ),
        text(
            "<b>Mistakes with the right text in hand.</b> The small model sometimes misreads "
            "a correct chunk. For example, one answer said any one of three conditions waives "
            "the AAMI excess, when all three are needed."
        ),
        heading("Limits of these numbers"),
        text(
            "<b>Small test set.</b> One question moves the overall hit rate by about 3 points "
            "and the table hit rate by about 8. Only 4 questions are unanswerable."
        ),
        text(
            "<b>Hits are counted strictly.</b> Some answers also appear on pages that aren't "
            "labelled, and those chunks count as misses."
        ),
        text(
            "<b>The manual review was done by an AI.</b> Claude read the answers. No person or "
            "insurance expert checked its judgements."
        ),
        heading("Rank of the first correct chunk, by question"),
        text(
            "1 means the right page came first. The app uses the top 3, so a rank of 4 or more "
            "means the model never saw a labelled page."
        ),
        table(
            ["Id", "Type", "Question", *RUN_NAMES],
            [
                [b["id"], b["type"], b["question"], rank(b), rank(a), rank(f)]
                for b, a, f in zip(
                    before["results"], after["results"], filtered["results"], strict=True
                )
            ],
            [16, 20, 71, 21, 21, 21],
        ),
        heading("Answers the automatic check passed but the manual review did not"),
        table(
            ["Run", "Id", "Answer", "Why it is not supported"],
            [
                [r["run"], r["id"], f"{r['answer_number']} of 3", r["why_it_is_not_supported"]]
                for r in review
            ],
            [32, 18, 16, 104],
        ),
    ]


def main() -> None:
    before = json.loads((RESULTS_DIR / "baseline.json").read_text())
    after = json.loads((RESULTS_DIR / "reranked.json").read_text())
    filtered = json.loads((RESULTS_DIR / "reranked_filtered.json").read_text())

    with open(RESULTS_DIR / "manual_review.csv", newline="") as file:
        review = list(csv.DictReader(file))

    with open(RESULTS_DIR / "repeat_runs.csv", newline="") as file:
        repeats = list(csv.DictReader(file))

    report = build_report(before, after, filtered, review, repeats)
    (RESULTS_DIR / "REPORT.md").write_text(to_markdown(report))

    output = RESULTS_DIR / "report.pdf"
    SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="InsureIntel AI: retrieval evaluation",
    ).build(to_pdf(report))
    print(f"Saved {output} and REPORT.md")


if __name__ == "__main__":
    main()
