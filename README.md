# InsureIntel AI

InsureIntel AI is a deployable insurance and finance RAG assistant designed for document Q&A, claims analytics, source citations, and risk insights.

## Evaluation

Measured on 36 questions over 3 insurance PDS documents, 32 of them answerable. "After" adds a cross-encoder reranker, which is off by default (`RERANKER_ENABLED=true` turns it on).

| Metric | Before | After |
|---|---|---|
| Hit rate @3 | 62.5% (20/32) | 81.3% (26/32) |
| Hit rate @5 | 71.9% (23/32) | 87.5% (28/32) |
| MRR | 0.562 | 0.695 |
| Hit rate @3, table questions | 38.5% (5/13) | 84.6% (11/13) |
| Hit rate @3, other questions | 78.9% (15/19) | 78.9% (15/19) |
| Wrongly says it doesn't know | 22.9% (22/96) | 8.3% (8/96) |
| Mean retrieval time | 50 ms | 206 ms |
| Faithful answers, after manual review | 72.7% (56/77) | 80.2% (73/91) |

The test set is small, so one question moves the overall hit rate by about 3 points.

See the [full report](eval/results/REPORT.md) for how this was measured, the problems met and what is still wrong.

## Project Goals

- Answer questions over insurance and finance documents
- Provide source-grounded responses with citations
- Integrate Kaggle insurance claims datasets
- Add claims analytics and risk insights
- Build a user-friendly Streamlit interface
- Keep the project deployable with Docker

## Tech Stack

- Python 3.11
- uv
- FastAPI
- Streamlit
- ChromaDB
- LangChain or LlamaIndex
- Kaggle datasets
- Docker

## Development Workflow

This project follows an issue-based GitHub workflow:

1. Create an issue
2. Create a feature branch
3. Make changes
4. Commit and push
5. Open a pull request
6. Merge into main after review