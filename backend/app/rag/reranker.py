from functools import lru_cache

from sentence_transformers import CrossEncoder

from backend.app.config import MODEL_DEVICE

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_CANDIDATES = 20


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL, device=MODEL_DEVICE)


def rerank_chunks(question: str, chunks: list[dict], k: int) -> list[dict]:
    """
    Score each chunk against the question and return the best k, best first.
    """
    if not chunks:
        return []

    scores = get_reranker().predict([(question, chunk["text"]) for chunk in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)

    return [chunk for _, chunk in ranked[:k]]
