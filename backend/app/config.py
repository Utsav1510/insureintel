import os


def _is_on(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


def reranker_enabled() -> bool:
    """Read RERANKER_ENABLED from the environment. Off unless set to true."""
    return _is_on("RERANKER_ENABLED")


def insurer_filter_enabled() -> bool:
    """Read INSURER_FILTER_ENABLED from the environment. Off unless set to true."""
    return _is_on("INSURER_FILTER_ENABLED")


def example_labels_enabled() -> bool:
    """Read EXAMPLE_LABELS_ENABLED from the environment. Off unless set to true."""
    return _is_on("EXAMPLE_LABELS_ENABLED")
