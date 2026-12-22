import os

LLM_PROVIDERS = ("ollama", "groq")

# Both models are small enough for a CPU, and the public demo has no GPU.
MODEL_DEVICE = "cpu"

# Limits for the public demo app (demo/app.py).
# MAX_UPLOAD_MB must match server.maxUploadSize in .streamlit/config.toml.
MAX_UPLOAD_MB = 10
MAX_PDF_PAGES = 100
MAX_QUESTIONS_PER_SESSION = 10
MAX_QUESTION_CHARS = 500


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


def llm_provider() -> str:
    """Read LLM_PROVIDER from the environment. Ollama unless set to groq."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower() or "ollama"

    if provider not in LLM_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}, not '{provider}'."
        )

    return provider
