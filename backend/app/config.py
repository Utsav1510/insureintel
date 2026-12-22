import os


def reranker_enabled() -> bool:
    """Read RERANKER_ENABLED from the environment. Off unless set to true."""
    return os.getenv("RERANKER_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
