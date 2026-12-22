# Evaluation results

36 questions over three insurance documents. 32 are answerable and 4 are not. Each question was answered 3 times by `llama3.2:3b`. "Reranker" retrieves 20 chunks, reranks them with `cross-encoder/ms-marco-MiniLM-L6-v2` and keeps 3. The last column also searches only the document each question is about, as if the user had picked the right policy, and labels worked examples in the prompt.

| Metric | Before | Reranker | Reranker + filter + labels |
|---|---|---|---|
| Hit rate @3, all | 62.5% (20/32) | 81.3% (26/32) | 87.5% (28/32) |
| Hit rate @5, all | 71.9% (23/32) | 87.5% (28/32) | 90.6% (29/32) |
| MRR, all | 0.562 | 0.695 | 0.756 |
| Hit rate @3, table | 38.5% (5/13) | 84.6% (11/13) | 84.6% (11/13) |
| Hit rate @5, table | 61.5% (8/13) | 92.3% (12/13) | 92.3% (12/13) |
| MRR, table | 0.375 | 0.695 | 0.695 |
| Hit rate @3, normal | 78.9% (15/19) | 78.9% (15/19) | 89.5% (17/19) |
| Hit rate @5, normal | 78.9% (15/19) | 84.2% (16/19) | 89.5% (17/19) |
| MRR, normal | 0.690 | 0.695 | 0.797 |
| Unanswerable: says it doesn't know | 75.0% (9/12) | 75.0% (9/12) | 100.0% (12/12) |
| Answerable: wrongly says it doesn't know | 22.9% (22/96) | 8.3% (8/96) | 4.2% (4/96) |
| Faithful answers, automatic check | 94.8% (73/77) | 100.0% (91/91) | 98.9% (91/92) |
| Faithful answers, after manual review | 72.7% (56/77) | 80.2% (73/91) | 85.9% (79/92) |
| Mean retrieval time | 50 ms | 206 ms | 230 ms |

Whether answers are correct was not scored. "Faithful" means supported by the text the model was given. The live demo uses a different model (`openai/gpt-oss-120b`), so the answer figures don't describe it.

A hit means a retrieved chunk is on a labelled answer page of the right PDF. MRR uses the first hit in the top 20. Faithfulness leaves out answers that say the document doesn't know.

## Read this before quoting the numbers

- **Small test set.** One question moves the overall hit rate by about 3 points and the table hit rate by about 8.
- **Don't quote the automatic faithfulness figure on its own.** The judge is the same 3B model that writes the answers, plus an exact check on figures, and it is too lenient. Claude, an AI assistant, read every answer it passed and rejected those in `manual_review.csv`.
- **Hits are counted strictly.** Some answers also appear on pages that aren't labelled, and those chunks count as misses.
- **One rescoring.** After the first two runs, the check for "I don't know" answers was found to miss the phrase "I don't have information". It was fixed and both files were rescored from their saved answers. That changed two reranked answers and no baseline answers.

## Run it again

Ollama must be running with `llama3.2:3b`, and the three PDFs must be in `eval/`.

```bash
uv run python eval/run_eval.py --output eval/results/baseline.json
uv run python eval/run_eval.py --reranker --output eval/results/reranked.json
uv run python eval/run_eval.py --reranker --insurer-filter --example-labels --output eval/results/reranked_filtered.json
uv run python eval/compare.py eval/results/baseline.json eval/results/reranked.json eval/results/reranked_filtered.json
uv run python eval/make_report.py
```

`manual_review.csv` belongs to the saved answers, so redo it after a new run. The answers and chunk text are not in this folder, because they contain the insurers' text. Each run writes them to `eval/debug/`, which git ignores. The root `README.md` lists the settings that turn each feature on in the app.

`repeat_runs.csv` holds the 10 extra answers for `aami-12` and `nrma-10` in the report. The `git_commit` values in the result files point to the private repo the runs were made in.
