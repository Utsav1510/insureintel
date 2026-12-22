# InsureIntel AI

Ask questions about insurance and finance PDFs, and check each answer against the source pages it came from.

- **Live demo:** https://insureintel-ai-utsav1510.streamlit.app
- **Evaluation report:** [PDF](eval/results/report.pdf) or [Markdown](eval/results/REPORT.md)

## Evaluation results

Adding a reranker put the right page in the top 3 results for 26 of 32 answerable questions, up from 20.

| Metric | Before | Reranker | Reranker + filter + labels |
|---|---|---|---|
| Hit rate @3 | 62.5% (20/32) | 81.3% (26/32) | 87.5% (28/32) |
| Hit rate @5 | 71.9% (23/32) | 87.5% (28/32) | 90.6% (29/32) |
| MRR | 0.562 | 0.695 | 0.756 |
| Hit rate @3, table questions | 38.5% (5/13) | 84.6% (11/13) | 84.6% (11/13) |
| Hit rate @3, other questions | 78.9% (15/19) | 78.9% (15/19) | 89.5% (17/19) |
| Wrongly says it doesn't know | 22.9% (22/96) | 8.3% (8/96) | 4.2% (4/96) |
| Faithful answers, after review by Claude | 72.7% (56/77) | 80.2% (73/91) | 85.9% (79/92) |
| Mean retrieval time | 50 ms | 206 ms | 230 ms |

Measured on 36 questions over 3 public Australian insurance documents, searched together. The last column searches only the policy each question is about, as if the user had picked the right one, and labels worked examples for the model.

**Before you quote these numbers**

- The test set is small. One question moves the overall hit rate by about 3 points.
- "Faithful" means supported by the text the model was given, not correct. Correctness was not scored.
- Claude, an AI assistant, did the manual review of the answers. No person or insurance expert checked it.
- The answers came from Llama 3.2 3B on a laptop. The live demo uses `openai/gpt-oss-120b`, so the "doesn't know" and "faithful" rows don't describe its answers.

The insurers' PDFs are not in this repo. [eval/README.md](eval/README.md) links to each one.

## How it works

1. Each PDF page is split into chunks of up to 1,000 characters.
2. An embedding model finds the chunks closest to the question.
3. An optional cross-encoder reranker re-sorts the top 20 and keeps the best 3.
4. A language model answers from those chunks only, and the app shows their pages.

Built with Python 3.11, LangChain, ChromaDB, sentence-transformers, Streamlit and FastAPI. Llama 3.2 runs locally through Ollama, and the demo uses Groq.

## Live demo

Upload your own insurance or finance PDF and ask a question. No documents come with the demo.

- PDFs can be up to 10 MB and 100 pages, with 10 questions per session.
- Your PDF is kept in memory for your session only and is not saved.
- Your question and the matching passages are sent to [Groq](https://groq.com), which runs the language model. Please don't upload anything confidential.
- The API limit is shared by all visitors, so the demo sometimes asks you to come back later.

The demo runs `demo/app.py` on [Streamlit Community Cloud](https://streamlit.io/cloud), with Python 3.11 and these secrets:

```toml
LLM_PROVIDER = "groq"
RERANKER_ENABLED = "true"
GROQ_API_KEY = "your Groq key, never saved in this repo"
```

## Run locally

This runs the same app with Llama 3.2 on your own computer, and your documents stay there. You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download).

1. Install Ollama and start it.
2. Download Llama 3.2:

   ```bash
   ollama pull llama3.2:3b
   ```

3. Start the app from the project folder:

   ```bash
   RERANKER_ENABLED=true uv run streamlit run demo/app.py
   ```

The app opens at http://localhost:8501. The first start downloads the two search models.

| Setting | What it does | Default |
|---|---|---|
| `LLM_PROVIDER` | `ollama` or `groq` | `ollama` |
| `GROQ_API_KEY` | your Groq key, only for `groq` | none |
| `GROQ_MODEL` | a Groq model name | `openai/gpt-oss-120b` |
| `RERANKER_ENABLED` | turns on the reranker | `false` |
| `INSURER_FILTER_ENABLED` | adds a policy dropdown to the full app, and an optional `insurer` to `/ask` | `false` |
| `EXAMPLE_LABELS_ENABLED` | marks worked examples in the prompt | `false` |

To keep settings in a file, copy `.env.example` to `.env` (Git ignores it) and add `--env-file .env` after `uv run`.

### Full app

The full app has a FastAPI backend and keeps an index of several documents on disk. Start each part in its own terminal:

```bash
uv run uvicorn backend.app.main:app
```

```bash
uv run streamlit run frontend/app.py
```

Documents indexed before the filter and labels were added need indexing again.

### Tests

```bash
uv run pytest
```

## Planned

- Claims analytics on public insurance claims data
- Leaving worked examples out of the search, which caused half of the unsupported answers left in the evaluation
