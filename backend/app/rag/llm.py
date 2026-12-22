import math
import os

import groq
import httpx
import ollama
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from backend.app.config import llm_provider

# Groq retired its Llama chat models for free and developer accounts on
# 16 August 2026. This is one of the replacements it recommends.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def get_local_llm():
    return ChatOllama(
        model="llama3.2:3b",
        temperature=0.2,
    )


def get_groq_llm():
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        raise ValueError("GROQ_API_KEY is not set, and LLM_PROVIDER=groq needs it.")

    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
    options = {}

    if model.startswith("openai/gpt-oss"):
        # These models reason before answering, which counts towards the limits.
        options["reasoning_effort"] = "low"

    return ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0.2,
        max_tokens=1024,
        timeout=60,
        # Show the limit message straight away instead of waiting and retrying.
        max_retries=0,
        **options,
    )


def get_llm():
    """Return the model chosen by LLM_PROVIDER."""
    if llm_provider() == "groq":
        return get_groq_llm()

    return get_local_llm()


def explain_llm_error(error: Exception) -> str | None:
    """
    Turn a model error into a message for the user, or None if it isn't one.
    """
    if isinstance(error, groq.RateLimitError):
        return (
            "The demo has reached its free API limit, which all visitors share. "
            f"Please try again {_wait_time(error)}."
        )

    if isinstance(error, groq.AuthenticationError):
        return "The demo's API key was not accepted. The owner needs to check GROQ_API_KEY."

    if isinstance(error, (groq.APIConnectionError, groq.InternalServerError)):
        return "The model service is not responding. Please try again in a minute."

    if isinstance(error, groq.APIError):
        return "The model service could not answer this question."

    if isinstance(error, ollama.ResponseError):
        return f"Ollama returned an error: {error.error}"

    if isinstance(error, (ConnectionError, httpx.ConnectError)):
        return "Could not reach Ollama. Start it with `ollama serve`."

    return None


def _wait_time(error: groq.RateLimitError) -> str:
    try:
        seconds = float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return "later"

    if seconds <= 60:
        return "in a minute"

    if seconds <= 3600:
        return f"in about {math.ceil(seconds / 60)} minutes"

    hours = math.ceil(seconds / 3600)
    return f"in about {hours} hours"
