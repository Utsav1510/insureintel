from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.config import MODEL_DEVICE

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": MODEL_DEVICE},
    )
